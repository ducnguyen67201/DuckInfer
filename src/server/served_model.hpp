#ifndef DUCKINFER_SERVER_SERVED_MODEL_HPP
#define DUCKINFER_SERVER_SERVED_MODEL_HPP

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>

namespace duckinfer {

// The supervised engine identifies its loaded checkpoint once, on its private
// startup pipe. Keep the operator's spelling of --model separate from the path.
struct ServedModel {
    std::string           public_id;
    std::string           family;
    std::filesystem::path snapshot;

    static constexpr std::size_t MAX_RECORD_BYTES = 16'384;
    std::string                  encode() const;
    static ServedModel           decode(std::string_view record, std::string_view expected_id);
};

}  // namespace duckinfer

#endif  // DUCKINFER_SERVER_SERVED_MODEL_HPP
