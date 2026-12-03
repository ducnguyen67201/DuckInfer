#ifndef DUCKINFER_TRANSPORT_IPC_ADDRESS_HPP
#define DUCKINFER_TRANSPORT_IPC_ADDRESS_HPP

#include <string_view>

namespace duckinfer::transport {

inline constexpr std::string_view AUTOMATIC_ENGINE_BIND_ADDRESS = "tcp://127.0.0.1:*";

void validate_ipc_address(std::string_view address);
void validate_local_engine_address(std::string_view address);

}  // namespace duckinfer::transport

#endif  // DUCKINFER_TRANSPORT_IPC_ADDRESS_HPP
