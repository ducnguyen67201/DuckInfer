#include "sampling_json.hpp"

#include "sampling_config.hpp"

#include <array>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace duckinfer::sampling_json {
namespace {

using Json = nlohmann::json;

double read_number(const Json & value, std::string_view name) {
    if (!value.is_number()) {
        throw std::invalid_argument(std::string(name) + " must be a number");
    }
    return value.get<double>();
}

template <class Integer> Integer read_unsigned_integer(const Json & value, std::string_view name) {
    if (value.is_number_unsigned()) {
        const auto number = value.get<std::uint64_t>();
        if (std::in_range<Integer>(number)) {
            return static_cast<Integer>(number);
        }
    } else if (value.is_number_integer()) {
        const auto number = value.get<std::int64_t>();
        if (std::in_range<Integer>(number)) {
            return static_cast<Integer>(number);
        }
    }
    throw std::invalid_argument(std::string(name) + " must be a nonnegative integer within range");
}

}  // namespace

bool is_field(std::string_view name) {
    return name == "temperature" || name == "top_k" || name == "min_p" || name == "top_p" ||
           name == "seed" || name == "repetition_penalty";
}

SamplingConfig parse(const Json & object) {
    if (!object.is_object()) {
        throw std::invalid_argument("sampling must be a JSON object");
    }
    SamplingConfig config;
    for (const auto & field : object.items()) {
        const auto & name  = field.key();
        const auto & value = field.value();
        if (name == "temperature") {
            config.temperature = read_number(value, name);
        } else if (name == "top_k") {
            config.top_k = read_unsigned_integer<std::uint32_t>(value, name);
        } else if (name == "min_p") {
            config.min_p = read_number(value, name);
        } else if (name == "top_p") {
            config.top_p = read_number(value, name);
        } else if (name == "seed") {
            config.seed = read_unsigned_integer<std::uint64_t>(value, name);
        } else if (name == "repetition_penalty") {
            config.repetition_penalty = read_number(value, name);
        } else {
            throw std::invalid_argument("Unsupported sampling field: " + name);
        }
    }
    validate_sampling_config(config);
    return config;
}

SamplingConfig parse_model_defaults(const Json & object) {
    if (!object.is_object()) {
        throw std::invalid_argument("generation_config must be a JSON object");
    }

    const auto do_sample = object.find("do_sample");
    if (do_sample != object.end() && !do_sample->is_null() && !do_sample->is_boolean()) {
        throw std::invalid_argument("do_sample must be a boolean");
    }
    auto defaults = Json::object();
    if (do_sample != object.end() && *do_sample == true) {
        defaults["temperature"] = 1.0;
        constexpr std::array<std::string_view, 4> SAMPLING_FIELDS{ "temperature",
                                                                   "top_k",
                                                                   "min_p",
                                                                   "top_p" };
        for (const auto name : SAMPLING_FIELDS) {
            const auto field = object.find(name);
            if (field != object.end() && !field->is_null()) {
                defaults[name] = *field;
            }
        }
    }
    const auto repetition_penalty = object.find("repetition_penalty");
    if (repetition_penalty != object.end() && !repetition_penalty->is_null()) {
        defaults["repetition_penalty"] = *repetition_penalty;
    }
    return parse(defaults);
}

Json encode(const SamplingConfig & config) {
    validate_sampling_config(config);
    auto object = Json::object();
    if (config.temperature) {
        object["temperature"] = *config.temperature;
    }
    if (config.top_k) {
        object["top_k"] = *config.top_k;
    }
    if (config.min_p) {
        object["min_p"] = *config.min_p;
    }
    if (config.top_p) {
        object["top_p"] = *config.top_p;
    }
    if (config.seed) {
        object["seed"] = *config.seed;
    }
    if (config.repetition_penalty) {
        object["repetition_penalty"] = *config.repetition_penalty;
    }
    return object;
}

}  // namespace duckinfer::sampling_json
