#ifndef DUCKINFER_SAMPLING_SAMPLING_JSON_HPP
#define DUCKINFER_SAMPLING_SAMPLING_JSON_HPP

#include "sampling_config.hpp"

#include <nlohmann/json_fwd.hpp>
#include <string_view>

namespace duckinfer::sampling_json {

// Recognize sampling keys and reject unsupported fields in a request's sampling object.
bool           is_field(std::string_view name);
SamplingConfig parse(const nlohmann::json & object);

// Model defaults honor do_sample for temperature and filters. Repetition penalty is independent.
SamplingConfig parse_model_defaults(const nlohmann::json & object);

// Preserve omitted options when sending a request to the engine.
nlohmann::json encode(const SamplingConfig & config);

}  // namespace duckinfer::sampling_json

#endif  // DUCKINFER_SAMPLING_SAMPLING_JSON_HPP
