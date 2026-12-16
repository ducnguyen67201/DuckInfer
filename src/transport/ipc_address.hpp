#ifndef DUCKINFER_TRANSPORT_IPC_ADDRESS_HPP
#define DUCKINFER_TRANSPORT_IPC_ADDRESS_HPP

#include <string_view>

namespace duckinfer::transport {

// A supervised engine binds to a free loopback port and reports the chosen address to the gateway.
inline constexpr std::string_view AUTOMATIC_ENGINE_BIND_ADDRESS = "tcp://127.0.0.1:*";

// Explicit IPC endpoints require a concrete ipc:// address.
void validate_ipc_address(std::string_view address);
// Gateway clients also accept a concrete TCP port on 127.0.0.1.
void validate_local_engine_address(std::string_view address);

}  // namespace duckinfer::transport

#endif  // DUCKINFER_TRANSPORT_IPC_ADDRESS_HPP
