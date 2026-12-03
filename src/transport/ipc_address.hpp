#ifndef DUCKINFER_TRANSPORT_IPC_ADDRESS_HPP
#define DUCKINFER_TRANSPORT_IPC_ADDRESS_HPP

#include <string_view>

namespace duckinfer::transport {

void validate_ipc_address(std::string_view address);

}  // namespace duckinfer::transport

#endif  // DUCKINFER_TRANSPORT_IPC_ADDRESS_HPP
