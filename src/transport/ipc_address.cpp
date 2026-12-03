#include "ipc_address.hpp"

#include <stdexcept>
#include <string_view>

namespace duckinfer::transport {

void validate_ipc_address(std::string_view address) {
    constexpr std::string_view prefix = "ipc://";
    if (!address.starts_with(prefix) || address.size() == prefix.size() || address == "ipc://*") {
        throw std::invalid_argument("Expected a concrete local endpoint such as ipc:///tmp/duckinfer/engine.sock");
    }
}

}  // namespace duckinfer::transport
