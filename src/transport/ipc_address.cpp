#include "ipc_address.hpp"

#include <charconv>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace duckinfer::transport {

void validate_ipc_address(std::string_view address) {
    constexpr std::string_view IPC_PREFIX = "ipc://";
    if (!address.starts_with(IPC_PREFIX) || address.size() == IPC_PREFIX.size() ||
        address == "ipc://*") {
        throw std::invalid_argument(
            "Expected a concrete local endpoint such as ipc:///tmp/duckinfer/engine.sock"
        );
    }
}

void validate_local_engine_address(std::string_view address) {
    constexpr std::string_view LOOPBACK_PREFIX = "tcp://127.0.0.1:";
    if (!address.starts_with(LOOPBACK_PREFIX)) {
        validate_ipc_address(address);
        return;
    }

    address.remove_prefix(LOOPBACK_PREFIX.size());
    unsigned int port        = 0;
    const auto * begin       = address.data();
    const auto * end         = begin + address.size();
    const auto [next, error] = std::from_chars(begin, end, port);
    if (error != std::errc{} || next != end || port == 0 || port > 65'535) {
        throw std::invalid_argument("Expected a concrete loopback TCP port for the engine");
    }
}

}  // namespace duckinfer::transport
