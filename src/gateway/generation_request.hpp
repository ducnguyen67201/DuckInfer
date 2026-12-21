#ifndef DUCKINFER_GATEWAY_GENERATION_REQUEST_HPP
#define DUCKINFER_GATEWAY_GENERATION_REQUEST_HPP

#include <nlohmann/json.hpp>
#include <string>
#include <string_view>

namespace duckinfer {

// Own all fields so the gateway can select a pipeline after the HTTP body goes away.
struct GenerationRequest {
    std::string    model;
    std::string    task;
    nlohmann::json input;
    nlohmann::json options;
    bool           stream = false;
};

// Normalize chat messages and explicit task requests before checking the served model.
// Throws std::invalid_argument for malformed or mixed payloads.
GenerationRequest parse_generation_request(std::string_view body);

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_GENERATION_REQUEST_HPP
