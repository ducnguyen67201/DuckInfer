#ifndef DUCKINFER_SAMPLING_SAMPLING_JSON_HPP
#define DUCKINFER_SAMPLING_SAMPLING_JSON_HPP

#include "sampling_config.hpp"

#include <nlohmann/json_fwd.hpp>
#include <string_view>

namespace duckinfer::sampling_json {

bool           is_field(std::string_view name);
SamplingConfig parse(const nlohmann::json & object);
SamplingConfig parse_model_defaults(const nlohmann::json & object);
nlohmann::json encode(const SamplingConfig & config);

}  // namespace duckinfer::sampling_json

#endif  // DUCKINFER_SAMPLING_SAMPLING_JSON_HPP
