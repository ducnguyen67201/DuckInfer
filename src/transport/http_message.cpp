#include "http_message.hpp"

#include <nlohmann/json.hpp>

namespace duckinfer {

HttpResponse http_error_response(HttpStatus status, std::string_view message) {
    const auto type =
        status >= HttpStatus::InternalServerError ? "server_error" : "invalid_request_error";
    return { status,
             nlohmann::json{ { "error", { { "message", message }, { "type", type } } } }.dump() };
}

}  // namespace duckinfer
